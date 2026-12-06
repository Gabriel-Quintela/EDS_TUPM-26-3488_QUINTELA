from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, SubmitField
from wtforms.validators import InputRequired, Email, Length, EqualTo
class LoginForm(FlaskForm):
    email = StringField('Email', validators=[InputRequired(), Email(), Length(max=254)])
    password = PasswordField('Password', validators=[InputRequired(), Length(max=128)])
    submit = SubmitField('Sign in')
class RegisterForm(LoginForm):
    password = PasswordField('Password', validators=[InputRequired(), Length(min=8,max=128)])
    confirm = PasswordField('Confirm password', validators=[InputRequired(), EqualTo('password')])
    submit = SubmitField('Create account')
class ActionForm(FlaskForm):
    submit = SubmitField('Continue')

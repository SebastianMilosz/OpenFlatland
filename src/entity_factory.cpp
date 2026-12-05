#include "entity_factory.hpp"

#include <typeinfo.hpp>
#include <utilities/LoggerUtilities.h>

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EntityFactory::EntityFactory( const std::string& name, ObjectNode* parent ) :
    ObjectContainer( name, parent ),
    InitialEnergy( this, "InitialEnergy", 1000.0F, codeframe::cPropertyInfo().Kind( codeframe::KIND_REAL ).Description("Starting energy of a creature") )
{
    //ctor
}

/*****************************************************************************/
/**
  * @brief Gives starting energy to new creatures, removes creatures without energy.
  *        Called once per step, after the world was synchronized
 **
******************************************************************************/
void EntityFactory::UpdateLife()
{
    // Iterate backward, Dispose erases from the container
    for ( int n = (int)Count() - 1; n >= 0; n-- )
    {
        smart_ptr<Entity> entity = smart_dynamic_pointer_cast<Entity>( Get( n ) );

        if ( smart_ptr_isValid( entity ) == false )
        {
            continue;
        }

        EntityEnergy& energy = entity->Energy();

        if ( energy.IsInitialized() == false )
        {
            energy.Initialize( (float)InitialEnergy );

            // Creatures without senses and muscles get the default ones
            if ( entity->GetEngine().HasWiring() == false )
            {
                entity->GetEngine().CreateDefaultWiring();
            }
            else
            {
                // Wired before these senses existed
                entity->GetEngine().EnsureVectorInput( "../../../Energy.EnergyVector" );
                entity->GetEngine().EnsureVectorInput( "../../../Scent.ScentVector" );
                entity->GetEngine().EnsureVectorInput( "../../../Motion.MotionVector" );
                entity->GetEngine().EnsureVectorInput( "../../../Motion.MotionSense" );
            }
        }
        else if ( energy.IsDepleted() == true )
        {
            LOGGER( LOG_INFO << "Creature " << entity->Identity().ObjectName() << " died: age " << (int)energy.GetAgeSteps()
                             << " steps, meals " << (int)energy.GetMeals() << ", energy gained " << (int)energy.GetEnergyGained() );

            // Position is read before the physics body is removed
            const b2Body* body = entity->GetDescriptor().Body;
            if ( (const b2Body*)nullptr != body )
            {
                const b2Vec2 position = PhysicsBody::sDescriptor::Meters2Pixels( body->GetPosition() );
                signalEntityDied.Emit( codeframe::Point2D<int>( (int)position.x, (int)position.y ) );
            }

            (void)Dispose( entity );
        }
    }
}

/*****************************************************************************/
/**
  * @brief Compares addresses only, the shell may already be gone
 **
******************************************************************************/
smart_ptr<Entity> EntityFactory::Find( const EntityShell* shell )
{
    for ( unsigned int n = 0U; n < Count(); n++ )
    {
        smart_ptr<Entity> entity = smart_dynamic_pointer_cast<Entity>( Get( n ) );

        if ( smart_ptr_isValid( entity ) && (static_cast<const EntityShell*>( smart_ptr_getRaw( entity ) ) == shell) )
        {
            return entity;
        }
    }

    return smart_ptr<Entity>( nullptr );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool EntityFactory::Dispose( smart_ptr<codeframe::ObjectNode> obj )
{
    smart_ptr<Entity> entity = smart_dynamic_pointer_cast<Entity>( obj );

    if ( smart_ptr_isValid( entity ) )
    {
        signalEntityDel.Emit( entity );
    }

    return ObjectContainer::Dispose( obj );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityFactory::CalculateNeuralNetworks()
{
    for ( unsigned int n = 0; n < Count(); n++ )
    {
        smart_ptr<ObjectNode> serializableObj = Get( n );

        Entity* entityObj = static_cast<Entity*>( smart_ptr_getRaw( serializableObj ) );

        if ( (Entity*)nullptr != entityObj )
        {
            entityObj->CalculateNeuralNetworks();
        }
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
smart_ptr<Entity> EntityFactory::Create( int x, int y, int z )
{
    smart_ptr<Entity> entity = smart_ptr<Entity>( new Entity( "Unknown", x, y ) );

    InsertObject( entity );

    signalEntityAdd.Emit( entity );

    return entity;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
smart_ptr<codeframe::Object> EntityFactory::Create(
                                                        const std::string& className,
                                                        const std::string& objName,
                                                        const std::vector<codeframe::VariantValue>& params )
{
    if ( className == "Entity" )
    {
        int x( 0 );
        int y( 0 );

        for ( auto it = params.begin(); it != params.end(); ++it )
        {
            if ( it->GetType() == codeframe::TYPE_INT )
            {
                     if ( it->IsName( "X" ) )
                {
                    x = it->IntegerValue();
                }
                else if ( it->IsName( "Y" ) )
                {
                    y = it->IntegerValue();
                }
            }
        }

        smart_ptr<Entity> obj = smart_ptr<Entity>( new Entity( objName, x, y ) );

        (void)InsertObject( obj );

        signalEntityAdd.Emit( obj );

        return obj;
    }

    return smart_ptr<codeframe::Object>();
}
